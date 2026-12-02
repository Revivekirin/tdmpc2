#!/usr/bin/env python3
"""Read-only HalfCheetah predictor-loss sensitivity on explicit NPZ banks."""

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tdmpc2"))

from research.dynamics_shift.checkpoints import file_sha256, load_checkpoint  # noqa: E402
from research.dynamics_shift.composer import CheckpointComposer  # noqa: E402
from research.dynamics_shift.evaluation import require_bank  # noqa: E402
from research.dynamics_shift.flatness_evaluation import evaluate_flatness  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nominal", type=Path, required=True, help="Nominal checkpoint directory")
    parser.add_argument("--snapshot", type=Path, help="Adaptation snapshot; omit for Frozen")
    parser.add_argument("--calibration-bank", nargs=2, metavar=("PATH", "SHA256"), required=True)
    parser.add_argument("--bank", nargs=3, action="append", metavar=("LABEL", "PATH", "SHA256"),
                        required=True, help="Held-out bank; repeat for nominal and shifted")
    parser.add_argument("--radius", type=float, action="append", required=True)
    parser.add_argument("--directions", type=int, default=8)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--starts", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args(argv)
    if not all(any(row[0] == kind or row[0].startswith(kind + "_") for row in args.bank)
               for kind in ("nominal", "shifted")):
        parser.error("Provide at least one nominal and one shifted held-out bank")
    if len({row[0] for row in args.bank}) != len(args.bank):
        parser.error("Bank labels must be unique")
    if args.output.exists():
        parser.error("Output already exists; historical results must not be overwritten")
    calibration = (Path(args.calibration_bank[0]), args.calibration_bank[1])
    banks = [(label, Path(path), sha) for label, path, sha in args.bank]
    require_bank(*calibration)
    for _, path, sha in banks:
        require_bank(path, sha)
    nominal = load_checkpoint(args.nominal, expected_task="nsgym-halfcheetah",
                              expected_action_dim=6)
    composer = CheckpointComposer(nominal)
    if args.snapshot:
        selected = load_checkpoint(args.nominal, args.snapshot,
                                   expected_task="nsgym-halfcheetah", expected_action_dim=6)
        controller = composer.compose(selected.descriptor.format, selected)
    else:
        selected = nominal
        controller = composer.compose("frozen")
    ascent_trace = []
    rows = evaluate_flatness(controller, selected.descriptor, calibration, banks,
                             args.radius, directions=args.directions, seed=args.seed,
                             steps=args.steps, starts=args.starts, batch_size=args.batch_size,
                             ascent_trace=ascent_trace)
    # Evaluation completes before any output is created.
    args.output.mkdir(parents=True, exist_ok=False)
    csv_path = args.output / "measurements.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    trace_path = args.output / "ascent_trace.csv"
    with trace_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("radius", "start", "iteration",
            "calibration_loss", "best_calibration_loss", "actual_radius"))
        writer.writeheader()
        writer.writerows(ascent_trace)
    manifest = dict(status="PASS", task="nsgym-halfcheetah",
                    checkpoint=str(selected.descriptor.path.resolve()),
                    checkpoint_sha256=selected.descriptor.source_sha256,
                    nominal_sha256=selected.descriptor.nominal_sha256,
                    config_sha256=selected.descriptor.config_sha256,
                    checkpoint_format=selected.descriptor.format,
                    adaptation_identity=selected.descriptor.adaptation_identity,
                    component_hashes=selected.descriptor.component_hashes,
                    calibration_bank=dict(path=str(calibration[0].resolve()), sha256=calibration[1]),
                    heldout_banks=[dict(label=label, path=str(path.resolve()), sha256=sha)
                                   for label, path, sha in banks],
                    geometry="mean(parameter_tensor_l2 / max(base_l2, 0.001*sqrt(elements)))^2",
                    radii=args.radius, directions=args.directions, steps=args.steps,
                    starts=args.starts, rng_seed=args.seed, batch_size=args.batch_size,
                    measurement_rows=len(rows), csv_sha256=file_sha256(csv_path),
                    ascent_trace_rows=len(ascent_trace),
                    ascent_trace_sha256=file_sha256(trace_path),
                    source_sha256={str(Path(__file__).resolve()): file_sha256(Path(__file__)),
                        str((ROOT / "tdmpc2/research/dynamics_shift/flatness.py").resolve()):
                            file_sha256(ROOT / "tdmpc2/research/dynamics_shift/flatness.py"),
                        str((ROOT / "tdmpc2/research/dynamics_shift/flatness_evaluation.py").resolve()):
                            file_sha256(ROOT / "tdmpc2/research/dynamics_shift/flatness_evaluation.py")})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
