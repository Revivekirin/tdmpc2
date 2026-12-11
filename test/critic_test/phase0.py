"""Stage gate: retain precise NOT_RUN checks when runtime assets are absent."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

from .audit import OUT, run as audit


def run():
    info = audit()
    blockers = []
    if not all(info["source_checks"].values()):
        blockers.append("Repository source implementation differs from audited patterns")
    if not info["assets"]["model_checkpoints"]:
        blockers.append("No local nominal model.pt checkpoint")
    if not info["assets"]["bank_indexes"]:
        blockers.append("No local indexed evaluation trajectory bank")
    for name in ("torch", "numpy", "gymnasium", "mujoco", "ns_gym"):
        if not info["dependencies"][name]:
            blockers.append(f"Missing Python dependency: {name}")
    runtime_reason = "; ".join(blockers) if blockers else "Runtime parity and simulator snapshot replay backend not yet completed"
    checks = {name: {"status": "PASS" if ok else "FAIL", "type": "static_source"}
              for name, ok in info["source_checks"].items()}
    for name in ("critic_logits_decoder_parity", "td_target_runtime_parity", "snapshot_trajectory_replay",
                 "cross_condition_snapshot_replay", "reference_objective_alignment", "finite_horizon_vs_bootstrap"):
        checks[name] = {"status": "NOT_RUN", "type": "runtime", "reason": runtime_reason}
    runtime_report = OUT/"metrics/runtime_smoke.json"
    runtime_accepted = False
    if runtime_report.is_file() and info["assets"]["model_checkpoints"] and info["assets"]["bank_indexes"]:
        measured = json.loads(runtime_report.read_text())
        bank_index = Path(info["assets"]["bank_indexes"][0]["path"])
        bank_hash = hashlib.sha256(bank_index.read_bytes()).hexdigest()
        model_path = Path(info["assets"]["model_checkpoints"][0]["path"])
        model_metadata = json.loads((model_path.parent/"metadata.json").read_text())
        runtime_accepted = (measured.get("status") == "PASS" and
                            measured.get("checkpoint_sha256") == model_metadata.get("model_sha256") and
                            measured.get("bank_index_sha256") == bank_hash and
                            measured.get("checks", {}).get("td_target_wrapper_parity") == "PASS" and
                            measured.get("checks", {}).get("fixed_action_seed_replay") == "PASS")
        if runtime_accepted:
            checks["td_target_runtime_parity"] = {"status": "PASS", "type": "runtime",
                                                  "evidence": str(runtime_report)}
            checks["fixed_action_seed_replay"] = {"status": "PASS", "type": "runtime",
                                                   "evidence": str(runtime_report)}
            checks["critic_logits_decoder_parity"] = {"status": "PARTIAL", "type": "runtime",
                                                      "reason": "Normalized logits and decoded Q were measured; independent decoder parity is pending"}
    result = {"phase0_status": "BLOCKED" if blockers else "PARTIAL" if runtime_accepted else "NOT_RUN", "blockers": blockers,
              "runtime_report_accepted": runtime_accepted,
              "checks": checks, "full_experiment_allowed": False}
    metrics = OUT/"metrics/implementation_checks.json"
    report = OUT/"reports/phase0_validation.md"
    metrics.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    lines = ["# Phase 0 validation", "", f"Status: **{result['phase0_status']}**", "",
             "## Blockers", ""] + [f"- {item}" for item in blockers]
    lines += ["", "## Static source checks", ""] + [f"- {k}: {v['status']}" for k,v in checks.items() if v["type"]=="static_source"]
    lines += ["", "## Runtime checks", "", runtime_reason, ""]
    lines += [f"- {k}: {v['status']}" for k,v in checks.items() if v["type"]=="runtime"]
    lines += ["", "Arbitrary snapshot restoration and objective alignment remain unverified.", ""]
    report.write_text("\n".join(lines))
    hypotheses = ("Existing nominal critic miscalibration", "Shift-induced value mismatch",
                  "Dominant additive bias", "Bootstrapped target bias",
                  "Insufficient optimization budget", "Representation bottleneck",
                  "Value accuracy-control mismatch")
    diagnostic = ["# Critic diagnostic status", "", "No E01–E08 experiments were executed in this checkout.",
                  "The source audit confirms implementation structure only; no numerical critic-recovery claim is supported.",
                  "", "| Hypothesis | Status |", "|---|---|"]
    diagnostic += [f"| {name} | not_evaluated |" for name in hypotheses]
    diagnostic += ["", "## Required next validation", ""] + [f"- {item}" for item in blockers]
    (report.parent/"critic_diagnostic_report.md").write_text("\n".join(diagnostic)+"\n")
    (report.parent/"paper_claims.md").write_text(
        "# Paper claims\n\nNo new critic-recovery claim is supported by these diagnostics. "
        "The existing predictive-improvement numbers must retain their original source and cannot be attributed to this run.\n")
    (report.parent/"limitations.md").write_text(
        "# Limitations\n\n" + runtime_reason +
        ". Phase 0 runtime checks and E01–E08 remain not evaluated.\n")
    return result


if __name__ == "__main__":
    run()
